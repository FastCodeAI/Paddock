# Bench2Drive (CARLA closed-loop)

<!-- summary: written by `python -m tools.doc_summaries` from model.yaml, benchmark.yaml and repos.yaml -->

| | |
|---|---|
| Loop | closed loop |
| Dataset | rendered by the simulator |
| Primary metric | `driving_score` |
| Adapter | [`adapters/benchmarks/bench2drive/`](../../src/paddock/adapters/benchmarks/bench2drive/) |
| Models paddock can run on it | [alpamayo15](../models/alpamayo15.md), [alpamayo2edge](../models/alpamayo2edge.md), [autoe2e](../models/autoe2e.md), [constant_velocity](../models/constant_velocity.md), [drivejepa](../models/drivejepa.md), [hipad](../models/hipad.md), [meteor](../models/meteor.md), [openpilot](../models/openpilot.md), [qwendrive](../models/qwendrive.md), [simlingo](../models/simlingo.md), [uniad](../models/uniad.md), [vad](../models/vad.md), [visionpilot](../models/visionpilot.md) |

<!-- /summary -->

[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) is a closed-loop
end-to-end driving benchmark on **CARLA 0.9.15**. The model drives the official
leaderboard's **220 short routes** (12 towns, 151 of the routes in Towns 12 and 13;
44 scenario types × 5), one
scenario per route, and is scored by the CARLA Leaderboard driving score. Every
ranked number here uses 50 of those routes (Alpamayo 1.5 and Qwen-Drive score 49 at
their own rates); see
[The 50 routes are not a sample of the 220](#the-50-routes-are-not-a-sample-of-the-220).

Closed-loop, like neuroNCAP: the model decides what happens next and errors
compound. The model runs behind paddock's HTTP policy node; the adapter spawns the
leaderboard evaluator per route and points a model-agnostic `AutonomousAgent`
(`agent.py`) at that node. The controller reads every plan at its own points
0.5, 1.0, ... 3.0 s ahead (`pid.on_grid`): a plan 0.5 s apart point for point,
and Alpamayo 2 Edge's, 0.1 s apart, at every fifth point; nothing is
interpolated, and a model whose spacing does not divide 0.5 s is refused before
anything launches. It tracks them with the Bench2Drive dual-PID controller,
reimplemented in `pid.py` (see *Notes*).

## What it measures

| Metric | Meaning | Direction |
|---|---|---|
| `driving_score` (primary) | `route_completion × infraction_penalty`, 0–100 | higher better |
| `route_completion` | % of the route driven before the episode ended | higher better |
| `infraction_penalty` | product of per-infraction coefficients, starts at 1.0 — a 0–1 **multiplier**, not a count | higher better |
| `collision_rate` | fraction of routes with ≥1 collision | lower better |
| `progress_km` | `Σ route_length_m × route_completion/100 / 1000` — distance actually exposed, and the denominator upstream's aggregate uses | context, not a score |
| collisions per progress km | a collision count divided by `progress_km`; the form upstream publishes (`statistics_manager.py:489-501`) | lower better |
| `min_speed_entries` | number of ego-to-traffic speed ratios `MinimumSpeedRouteTest` recorded — about 20 per route by construction, so a **count of checkpoints reached**, not of violations | context, not a score |
| `below_100_percent` | share of those recorded ratios below background-traffic speed | lower better |
| `ended_stuck`, `ended_over_time`, `ended_collision` | with the early stop on (*Ending routes early*): share of routes that rule ended, 0/1 per route | lower better |
| `ended_manual` | share of routes a person ended by hand (a run with one is `valid: false`) | context, not a score |

The infraction-penalty coefficients are CARLA Leaderboard's: collision-vehicle
×0.60, collision-pedestrian ×0.50, collision-static ×0.65, red light ×0.70, stop
sign ×0.80, scenario timeout ×0.70, yield-to-emergency ×0.70. **Two terms are
switched off at the pinned revision** (`statistics_manager.py`): off-road is
weighted 0 and `MIN_SPEED_INFRACTION` is tagged `'unused'`. There is no direct
minimum-speed multiplier. Slow driving can still reduce
completion through blocking or timeout. Recorded minimum-speed entries include
checkpoint percentages above 100%, so their count alone is not speed compliance;
see the [harness audit and normalized tables](bench2drive-speed-normalization.md).
The published campaign calls every model once per simulator tick (20 Hz); what the
same routes score with each model driven at its own replan rate instead is in
[native inference rate](bench2drive-native-rate.md). An episode ends when the
car finishes, gets **blocked** (stuck too long), **deviates** >30 m off route,
**times out**, or hits the evaluator's 4000-frame cap; `route_completion`
freezes at whatever % was reached. All of those are the benchmark working and
they score.

### What does *not* score

The evaluator writes a numeric record for a route that never really ran and
marks it only in the record's `status`. The adapter reads that field and fails
the episode (`RuntimeError`, so the run is stored `partial` / `valid: false`)
for every failure the evaluator distinguishes:

| `status` | Cause | Evaluator exit code |
|---|---|---|
| `Failed - Agent crashed` | exception in `agent.py` — a node HTTP 500, a NaN plan, a missing sensor | **0** |
| `Failed - Agent couldn't be set up` | `setup()` raised | −1 |
| `Failed - Agent's sensors were invalid` | sensor layout rejected | −1 |
| `Failed - Simulation crashed` | CARLA died or the scenario failed to load | −1 |

A non-zero exit or a timeout fails the episode before `results.json` is read at
all. `results.json` existing is not a signal: the evaluator writes it, empty, at
startup. The distinction is tested in `tests/test_harness.py` against the
status strings in `statistics_manager.py` at the pinned revision.

Every attempt that scores nothing leaves `failure.json` beside its `results.json`,
because a CARLA crash and an attempt cut off by a restart leave the same empty
checkpoint. It says what ended the attempt -- `carla_crash` with CARLA's signal,
`timeout`, `evaluator_exit`, `no_results`, or `not_scored` with the statuses
above -- with the last game time the agent logged, the exit code, and the guard's
reason when the guard killed the evaluator (see *Running a sweep in parallel*).
CARLA's crash handler is read first: after a crash the evaluator hangs in its own
shutdown until the guard or the timeout ends it, and either alone would hide the
crash. An attempt cut off by a restart leaves none.

## Site setup

Two commands put everything in place:

```bash
paddock data fetch carla --dest /data/carla0915   # CARLA 0.9.15 and the maps with Towns 12, 13 and 15; 15.8 GB
paddock setup --bench bench2drive                 # Bench2Drive at its pin, and the Python that drives CARLA
```

Each prints the line it needs in `paddock.toml`. CARLA and the Bench2Drive
checkout live wherever this machine keeps them; declare them in `paddock.toml`
(never committed):

```toml
[benchmarks.bench2drive]
python      = "/path/to/conda/envs/b2d/bin/python"  # CARLA-client env, see prerequisites
carla_root  = "/path/to/carla0915"                   # contains CarlaUE4.sh
repo        = "/path/to/Bench2Drive"                 # has leaderboard/ + scenario_runner/
routes_file = "bench2drive220.xml"                   # under repo/leaderboard/data/ (default)
# routes_subset = "1711,1773,1790"   # pin the run to these route ids; recorded in run.json
# per_route_timeout_s = 5400         # default; must cover CARLA's boot + the route, see Cost
# connect_timeout_s   = 60           # default; one attempt to reach a booting CARLA, see Cost
# carla_port = "2000"                # the evaluator moves up to the first free port from here
# tm_port    = "8000"                # traffic manager port, likewise
# gpu_rank   = "0"                   # CARLA's -graphicsadapter
# record     = "false"               # the per-tick record; ~100 KB a tick on paddock's rig
# record_inputs = "false"            # with record: each tick's whole request, for offline replay; ~2.5 MB a tick
# stop_stuck_s       = "30"          # end a route 30 s after its last 3 m of progress; see Ending routes early
# stop_expert_factor = "4"           # end a route at 4x the expert's time on it; needs `expert`
# stop_on_collision  = "true"        # end a route at the first collision the leaderboard records
# expert = "/path/to/expert"         # what `python -m tools.benchmarks.bench2drive.expert summarize` wrote
# camera_rig = "paddock"             # or "bench2drive" / "kitscenes": see Camera rig; any other is valid: false
# recordings = "/path/to/runs"       # where the website videos find recorded drives; default: [roots] runs
```

Every key above is read by the adapter; nothing else is. `routes_subset` changes
*what is measured*, so it is written to `run.json` and hashed into the run id.
So do the `stop_*` settings, whose rules the run's notes also state, and a
`camera_rig` other than paddock's.

**How often the model is asked for a plan** is the model's own `planning_hz`
(`model.yaml`, `capabilities`). The client asks the node once per
1/`planning_hz` seconds and follows the last plan unchanged in between; a model
without it is asked every 0.05 s tick. Drive-JEPA declares 2 Hz, Qwen-Drive 2 Hz, AutoE2E 10 Hz,
METEOR 5 Hz, Alpamayo 1.5 10 Hz, Alpamayo 2 Edge 10 Hz, UniAD and VAD 2 Hz. A model's own
`bench2drive.yaml`, beside its `model.yaml`, may set another rate for Bench2Drive alone (`planning_hz`, 0
for every tick; any other key is refused): HiP-AD's asks it every tick, as its own CARLA agent runs, and
there its node also sends the control its agent's own PID computes (`extras["native_control"]`), which
the client applies as it is (docs/models/hipad.md). The rate is
recorded as `config.infer_hz` and hashed into the run id, and the host's
`PADDOCK_INFER_HZ` overrides it for every model. Where that replaces the model's
own rate, the run records the declared rate beside it (`config.planning_hz`) and
is stored `valid: false`: an operator's rate. A pooled record carries the rate
too, and ranks at the model's own (*Pooling recorded routes*, below).

**Between plans, a model asked slower than its history** (`native_input_hz` above the rate it is
asked at) is handed a frame at that rate with `POST /observe`: the same body as `/infer`, no plan
asked, the plan in force unchanged. Qwen-Drive plans at 2 Hz and reads sixteen ego poses on a
0.1 s grid, so it observes at 10 Hz; asked at 2 Hz with nothing in between, its pose history came
five times sparser than it was trained on (the native-rate campaign's QwenDrive row). The rate is
recorded as `config.observe_hz` and hashed into the run id; a model that asks at its input rate
(Alpamayo 1.5, AutoE2E) or declares none never observes, and its run id is unchanged.

Prerequisites (all outside this repo):

- **CARLA 0.9.15** installed at `carla_root` (`CarlaUE4.sh` must exist, and
  `PythonAPI/carla/agents/` — the agent imports `RoadOption` from it), with the
  additional maps imported: all 220 routes are in Towns 12, 13 and 15, which
  ship separately. `paddock data fetch carla` downloads both from CARLA's own
  host and unpacks the maps into the CARLA folder, which is all CARLA's
  `ImportAssets.sh` does. The maps archive has its own copy of 3,221 of the
  simulator's files, and CARLA's install keeps the maps' copy, so the command
  unpacks the maps second and refuses the other order. The evaluator
  self-launches CARLA; you do not start it yourself.
- The **Bench2Drive checkout** at the revision pinned in `repos.yaml`
  (`leaderboard/` + `scenario_runner/` + the routes XML under `leaderboard/data/`).
  Nothing from Bench2DriveZoo is needed: the PID tracker its baselines use is
  vendored here.
- A **CARLA-client interpreter** (`python` above) that can import `carla`,
  `cv2`, `numpy` and `requests`. `paddock setup --bench bench2drive` builds one:
  Python 3.8 with the versions in
  [`client-requirements.txt`](../../src/paddock/adapters/benchmarks/bench2drive/client-requirements.txt),
  which are those of the working environment on the machine Paddock is
  developed on. It goes where `python` points, or in the clone's `.venv`, and
  an existing environment there is left alone.
  `carla` may be the pip package or the egg the 0.9.15 release ships under
  `PythonAPI/carla/dist/`. The adapter puts the egg on the path only for an
  interpreter with no `carla` of its own, because the egg needs the system's
  `libtiff.so.5`, which newer systems no longer ship; PyPI's wheel, which the
  setup installs, carries its own copy. `agent.py` and `pid.py` are kept
  3.8-compatible.

`paddock doctor` runs the adapter's `preflight()`, which checks all of the above
— including a real import of everything `agent.py` needs, inside that
interpreter — so a missing piece is reported in seconds, not after CARLA has
booted on the first route.

## Render quality

The pinned evaluator launches CARLA at its default (Epic) quality. A one-line
local edit, `-quality-level=Low` on the launch line in `leaderboard_evaluator.py`,
renders the sky black at midday and the wet-road decal layer as white speckle —
frames that exist in no training distribution and are not the benchmark's. It
leaves no trace in `run.json`, and it produced a full set of results at one site
before anyone looked at a frame. `preflight()` now refuses an evaluator that
contains the flag. If a site genuinely needs Low, make it a patch under
`patches/Bench2Drive/` so the change is on the record and travels with the pin.

## Camera rig

Every model is driven through the same cameras: paddock's rig, nuScenes' six
views at half nuScenes' 1600x900, plus three models' own: openpilot's pair,
SimLingo's one 110 deg 1024x512 front camera, 1.5 m behind the vehicle origin and
2.0 m up (`CAM_SIMLINGO`), and HiP-AD's six, Bench2Drive's own rig at 1600x900 and
1.6 m up (`CAM_HIPAD_FRONT` and the other five), each rendered only for the model
that declares it (`rig.py`). A model gets its own cameras when paddock's would show
it a rig it never trained on: HiP-AD is the one six-camera model here trained on
Bench2Drive's data, where UniAD and VAD trained on nuScenes, which paddock's six
follow. A site can
name another rig to ask how much a model's drive depends on its cameras:

| `camera_rig` | what it renders |
|---|---|
| `paddock` (default) | six 800x450 views, 70 deg (back 110), 1.5 m up; openpilot's, SimLingo's and HiP-AD's own cameras for those models |
| `bench2drive` | Bench2Drive's own rig, which its dataset was recorded with (`tools/data_collect.py` at 7ec25d1): the same six at 1600x900, 1.6 m up |
| `kitscenes` | KITScenes' roof pod, approximated from the calibration in `kitscenes.md`: an 88 x 54 deg front 1.8 m up and 87 x 63 deg side and rear views 2.0 m up |

Another rig changes what the model is shown, so it is in `run.json` and the run
id, and the run is `valid: false` with the rig named in its notes. It also
changes how the frames travel: a frame of a megapixel or more goes to the node
as JPEG (q95), the rest raw (`recorder.wire_codec`), so both other rigs' views
arrive JPEG-compressed where paddock's arrive raw, and a comparison between
rigs changes the two at once. The agent
writes the rig it rendered beside each recorded route as `rig.json`, and
`route_video` draws plans onto the front camera through it. The `kitscenes`
front differs in size from its ring: it suits a model that packs each view on its
own (AutoE2E), not one that stacks the raw frames.

## Cost

**The evaluator boots CARLA afresh for every route.** On the site measured that
is about ten minutes of Town12 map load per route (a little more at default
quality), before any driving. Wall clock per route is therefore roughly

    boot (~600 s)  +  game_time / realtime_factor

where a long route rides the 4000-frame cap (200 s of game time at 20 Hz), and
the real-time factor is the model's, not CARLA's. Measured on one machine, at
Low quality, single GPU:

| Model | real-time factor | mean wall / route | 220 routes |
|---|---:|---:|---:|
| Alpamayo 1.5 | 0.04–0.06× | ~2500 s | ~150 GPU-h |
| openpilot | ~0.13× | ~840 s | ~50 GPU-h |
| Drive-JEPA | 0.2–0.3× | ~470 s | ~30 GPU-h |
| VisionPilot | ~0.45× | ~370 s | ~25 GPU-h |

Two things follow. `per_route_timeout_s` has to cover boot **plus** the route:
the old default of 1800 s timed out every long Alpamayo route and recorded
nothing for it, which is why the default is now 5400 s. And a full sweep of all
four models at three repetitions is on the order of **750 GPU-hours** on one
card — run the slow model last, and gate on a small subset first (`--scene`
with a handful of route ids, or `routes_subset`) until every model completes
routes cleanly.

The evaluator's own start-up is `time.sleep(30)`, then up to 20 connection
attempts. Upstream, each attempt waits the full client timeout (`--timeout`,
600 s), so a CARLA that needed more than 30 s to come up cost ten minutes before
the retry that connected at once. That happened on 3 of 10 routes of the
2026-10-16 gate smoke (`load_world failed , attempts=0` / `time-out of 600000ms`
/ `load_world success , attempts=1` in `evaluator.log`), about 30 minutes in
all. Patch `0002` gives the attempts a timeout of their own,
`--connect-timeout`, which the adapter passes as `connect_timeout_s` (60 s by
default); the client goes back to `--timeout` once connected, because that same
value bounds the large towns' world load and the agent and tick watchdogs.

## Ending routes early

Off unless the site sets it. A route the car will not finish still drives until
the leaderboard ends it, and the leaderboard is patient: its blocked test waits
60 s under 0.1 m/s, and the scenarios that make the ego wait for a gap
(AccidentTwoWays, ConstructionObstacleTwoWays, HazardAtSideLane, ...) switch that
test off, which leaves the 4000-tick cap. In the first 25 routes of the October
openpilot sweep, three stood still for 130–195 s of game time each, 27–42 min
of wall clock apiece.

Three settings end a route sooner (`early_stop.py`):

| setting | ends the route when |
|---|---|
| `stop_stuck_s` | the ego has gone this many game seconds without getting 3 m further along the route (the blocked test's 0.1 m/s over 30 s). Progress, not speed, so a car that a driver-resume nudge keeps creeping counts too. The clock pauses while the ego waits at a red or amber light -- inside the light's trigger box, or up to 50 m short of the next light on the route, which is where a car queued behind others stands -- so a short window does not end every route that meets a red signal, and the clock runs on from where it was when the light turns; it does run while the car yields to a pedestrian or waits for a gap, so a window of a few seconds cuts those scenes short too |
| `stop_expert_factor` + `expert` | the game clock reaches this multiple of Think2Drive's time on the route (`duration_s` of `<expert>/<route>/expert_traj.json`). The nine routes with no expert clip get the stuck rule alone; the run's config names the site's routes with none (`early_stop.no_expert`), so they are on the record and in the run id. Preflight refuses an `expert` directory with no `expert_traj.json` in it (drives fetched, never summarized) |
| `stop_on_collision` | the leaderboard's own `CollisionTest` records a collision with a static object, a vehicle or a pedestrian: the events the infraction penalty is computed from, read by the agent through the ScenarioManager, one tick after the contact. Not its `actual_value`, which also counts a brush with the sidewalk that is neither recorded nor penalised. A run with it is `valid: false`: Bench2Drive charges a collision as a penalty (×0.50–0.65) and lets the car drive on, so a route ended at one scores something else |

And one stop that is not a rule: a route ends **by hand** when its directory
grows a `stop_request` file while it drives, which the dashboard's "Stop route"
button writes (`POST /api/stop?route=<id>`, 127.0.0.1 only). The route is scored
as it stood, and the run is `valid: false`, its notes counting the routes ended
by hand: a moment a person chose is not one any rule reproduces. With `--runs N`
the request stops the route, every repetition left of it too: each of those ends
on its first tick, so the worker moves on.

The agent ends the route through the leaderboard's own tick cap, which `preflight`
checks the checkout still has, so the route is scored as it stands: the route
completion and infractions of that moment, status `Failed - TickRuntime`. Beside
`results.json` it writes `early_stop.json` with the rule that fired (`null` if
none did), the game time, and the route's own budget, and with `--runs N` one
such record per repetition under `repetitions`; the metrics carry it per route
as `ended_stuck` / `ended_over_time` / `ended_collision` / `ended_manual` (the
share of the route's repetitions, so 0 or 1 with one). The dashboard lists such a route as "Stopped: <reason>", and its video
says why it ended.

A route the stuck or over-time rule ends is a **failed drive**, and the run ranks. A car in a
driving scene is expected to move; one that gets no further along its route for
`stop_stuck_s`, or needs `stop_expert_factor` times the expert's time, has failed
the scene, so the route is scored as it stood when it ended. The rules are in the
run's config, and so in its run id, and its notes say which rules it ran under
and why its scores stand; the ingest carries both into a pooled run. What it
changes against a run to Bench2Drive's own end: a car that would have crept on
after the window, or finished just after its budget, scores what it had at the
cut. 1825 crept from 14 m to 20 m between 34 s and the 4000-tick cap (RC 15.19
without the rule, 10.65 with it), and 2802 was cut at 4x the expert's 19.1 s,
104 m along a 112 m route (RC 92.86). A pool of runs that stopped routes under
*different* rules, or of some runs with the rules and some without, does not rank:
one mean describes none of them.

Choose the factor from what the model needs, not from the expert: on the five
routes openpilot completed in the sweep above it took 1.6–2.9× Think2Drive's
time, so a factor of 1 would have cut every one of them short. Of Think2Drive's
own 211 drives, 3 stand still for longer than 30 s.

## Repetitions

`--runs N` reaches the evaluator as `--repetitions N`; the route's metrics are
the mean over its repetitions. A repetition whose record carries a crash status
(§ *What does not score*) is **dropped from that mean, not averaged and not
fatal**: with `--runs 3`, one crashed repetition must not throw away two that
drove, and its filled-in score must not count either. `n_runs` says how many
repetitions scored and `n_crashed` how many did not, so a thin average is
visible as thin. Only when every repetition crashed does the episode fail.

Run-to-run variance is real here — the same model on the same route has scored
0 and 100 on consecutive runs when its node did not engage — so treat a single
repetition as a smoke test, not a measurement.

## Efficiency and comfort

Every route writes `metric_info/<save_name>/metric_info.json` under the run's
artifact directory: per-tick ego acceleration, angular velocity, heading
vectors, position and rotation — the six fields Bench2Drive's
`tools/efficiency_smoothness_benchmark.py` reads (`AutonomousAgent.get_metric_info`
at the pinned revision), keyed by the `save_name` the evaluator hands the agent.
It is written whether or not `record` is on: these are metrics, not debugging
frames, and at a few hundred kilobytes a route they cost nothing.

Bench2Drive's own tools then score a sweep. They live in the checkout and expect
the leaderboard's layout — a folder of `results.json` files and one directory of
`metric_info` — which a paddock run provides:

```bash
RUN=/path/to/runs/bench2drive/<model>/<run_id>       # the run's artifact dir
mkdir -p $RUN/leaderboard && for d in $RUN/*-Town*/; do
  cp "$d/results.json" "$RUN/leaderboard/$(basename $d).json"; done
cd /path/to/Bench2Drive
python tools/merge_route_json.py -f $RUN/leaderboard/            # -> merged.json
python tools/ability_benchmark.py -r $RUN/leaderboard/merged.json
python tools/efficiency_smoothness_benchmark.py \
  -f $RUN/leaderboard/merged.json -m $RUN/metric_info/
```

`merge_route_json.py` assumes **exactly 220 routes** and silently scores a
missing one as 0, and it does not understand repetitions (it counts records):
run each repetition into its own run (three `paddock run … --runs 1`) if you
intend to feed the upstream tools, and check `n_expected` against `n_samples`
in `run.json` before believing a merged number.

For a pooled record, one command runs the same scripts on exactly the record's
routes and writes their answers beside it, as `upstream_scores.json`:

```bash
PADDOCK_CONFIG=<sweep>/paddock.toml python -m tools.benchmarks.bench2drive.upstream_scores \
    results/bench2drive/<model>/<run_id> --runs <the ingest block's runs root>
```

Bench2Drive's scorers need two packages in the CARLA-client interpreter that driving
does not: `scipy`, which `efficiency_smoothness_benchmark.py` imports, and `networkx`,
which CARLA's route planner imports for `ability_benchmark.py`.
`paddock setup --bench bench2drive` installs both (scipy 1.5.4, networkx 2.2); an
interpreter built by hand needs `<python> -m pip install scipy networkx`. Without them
the tool stops and names the missing one.

It finds the routes the way `paddock ingest` did, and refuses unless each is the very
`results.json` the record pooled: the run and sha256 the ingest wrote for it to the
record's `samples.jsonl`, under the runs root of the config it pooled with. So run it
with that config. It runs Bench2Drive's
code at the pinned checkout in the CARLA-client interpreter
(`upstream_scores_client.py`): success as `merge_route_json.py` counts it, efficiency
and comfort through `efficiency_smoothness_benchmark.py`'s own functions, and the
abilities as `ability_benchmark.py` scores them, per route. The traffic-sign test is
inline in that script's `main`, so the client restates it, and checks the per-route
credits against `main`'s own pooled numbers on the same routes before it writes
anything. Pooled values are over the record's routes, so a route set aside for every
model is in none of them; each route's row is in the file, so the 220-divisor
convention can be recomputed. `ability_benchmark.py` divides by each ability's route
count, so a record without a route of every ability cannot be scored by it, and the
tool says so. A `metric_info.json` that is missing or empty leaves that route's
comfort out, with the reason in its row. Its efficiency still counts, because
efficiency needs only `results.json`. The file counts the routes each pooled comfort
and efficiency are over.

## Running

```bash
paddock run --bench bench2drive --model drivejepa                 # all routes
paddock run --bench bench2drive --model drivejepa --scene 1773    # one route id
paddock run --bench bench2drive --model drivejepa --scene 1711,1773,Town13
paddock run --bench bench2drive --model all --scenarios ParkedObstacle,AccidentTwoWays
paddock run --bench bench2drive --model drivejepa --runs 3        # 3 repetitions per route, averaged
paddock run --bench bench2drive --model drivejepa --dry-run       # enumerate, start nothing
```

`--scene` selects route ids or towns (comma-separated; omit it for every route),
`--scenarios` filters by scenario type. An unknown id, town or type is reported
before the model loads. `--runs N` is forwarded as `--repetitions N`; the
per-route metrics are the mean over repetitions and `n_runs` records how many.

Each route leaves `results.json` and `evaluator.log` (the evaluator's stdout and
stderr, streamed as it runs, so a hung route can be read while it hangs) under
the run's artifact dir, alongside the canonical `run.json` / `metrics.json`
paddock writes. With `record = "true"` it also leaves front/BEV frames, a
per-tick `log.csv`, and the analysis record (`recorder.py`):

| file | what |
|---|---|
| `ticks.jsonl` | one line per tick: the six plan points the controller followed, 0.5 s apart (for a model that plans 0.5 s apart, the reply's `trajectory`; for Alpamayo 2 Edge, every fifth of its 64 points, so its other 58 are in no record), every `extras` field of the reply, what it was sent besides pixels (command, navigation, the `route_xy` polyline, speed), the actuation and `/infer` latency, and state the model never sees: actors within 60 m, the lane under the ego, progress along the route, the next light and stop sign |
| `route_plan.json` | the leaderboard's route at its own 1 m spacing, with the lights and stop signs on it |
| `actors.jsonl` | blueprint, role and extent of each actor, once |
| `model_<camera>/` | quarter-size thumbnails of every camera the model reads, at 10 Hz (openpilot's pair as `model_road` / `model_wide`) |
| `inputs/<tick>.npz` | only with `record_inputs = "true"` as well: the tick's whole request -- every model camera's frame exactly as sent (uint8, lossless) and the rest of the body -- so the route can be fed to a model again offline (`tools/benchmarks/bench2drive/replay.py`). ~2.5 MB a tick for six 800×450 views: a few routes' worth for a deep dive, not a sweep's |

None of it reaches the model, and a failure in it disables the record without
stopping the route.

### Seeing a route

Three tools under `tools/benchmarks/bench2drive/` read those recordings, for any
model; the driver's name comes from `{runs}/bench2drive/<model>/`:

```bash
# Think2Drive's own drives of the routes (Bench2Drive's expert), anno/ only, SHA-256 checked
python -m tools.benchmarks.bench2drive.expert fetch --out <expert> --routes 1711,1852
python -m tools.benchmarks.bench2drive.expert summarize --out <expert>
# a video and a summary still per route: front camera, BEV with plan / expert / route,
# the model's cameras and what it reported, route map, speed / progress / controls, score card
python -m tools.benchmarks.bench2drive.route_video --runs {runs}/bench2drive/<model> \
    --expert <expert> --routes-xml <repo>/leaderboard/data/bench2drive220.xml --out <dir>
# a dashboard on 127.0.0.1 that renders each route as it finishes; --root must contain {runs},
# because live frames are served by their path below it
python -m tools.benchmarks.bench2drive.dashboard serve --root <dir> --runs {runs}/bench2drive/<model> \
    --expert <expert> --routes-xml <repo>/leaderboard/data/bench2drive220.xml \
    [--routes 1711,1852] [--title "checkpoint, rate"] [--port 8765]
```

### Videos for the website

`python -m tools.site.videos bench2drive --out DIR` draws the website's Bench2Drive
videos with `render.py` (`showcase`, `render_sample`), as neuroNCAP's are drawn.

- **Which routes.** `showcase` reads the per-route driving scores of the runs the
  results table shows (the 220-route column) and takes the hardest route of each of
  Bench2Drive's abilities Overtaking, Merging and Emergency braking (lowest score
  averaged over every model), then the route where the models disagree most (widest
  best-to-worst gap). No scenario type is shown twice. Each caption says the rule.
- **What a tile shows.** Each model's front camera with the plan it was following
  drawn on (`ticks.jsonl` `plan`, projected with the route's own `rig.json`), one
  frame every second tick (10 fps, real time), all tiles on one clock. A drive that
  ended dims on its last frame. A plan of zeros (the model choosing to stand still)
  is labelled "plan: stay stopped".
- **Where the frames come from.** A ranked run keeps no frames: the 220-route
  protocol drives with `record = "false"`. So the chosen routes are driven again with
  `record = "true"`, by each model on the code and settings of its ranked run, into
  `[benchmarks.bench2drive] recordings` (default `[roots] runs`); `render_sample`
  takes the newest scored recording of the route per model. Bench2Drive does not
  repeat a drive exactly (see Repetitions), so a tile's bar gives both scores:
  this drive's and the ranked run's.

`paddock run ... --resume <run_id>` continues a run in place: a route whose
`results.json` holds a record for every repetition is reused as it was read
(`harness.completed_metrics`), and every other route -- killed mid-drive,
crashed, never started -- is driven. A reused route carries no `duration_s`;
that is the harness's own clock and is not on disk.

## Running a sweep in parallel, and after a reboot

A full sweep is 220 routes of up to ~40 minutes each at the real-time factors in
*Cost*, so it runs as several `paddock run` workers side by side, one CARLA each.
`campaign.py` in this adapter keeps such a sweep moving, and
`tools/benchmarks/bench2drive/restart_campaign.sh` wraps it in one idempotent
command for after a reboot, a shutdown, or when finished workers leave the rest
of the routes unevenly spread:

```bash
# a copy of the site config whose [roots] runs is this sweep's own (below)
export PADDOCK_CONFIG=/path/to/sweep/paddock.toml PADDOCK_PYTHON=/path/to/paddock/venv/bin/python
tools/benchmarks/bench2drive/restart_campaign.sh --model openpilot --workers 5
tools/benchmarks/bench2drive/restart_campaign.sh --model openpilot --workers 5 --rebalance
tools/benchmarks/bench2drive/restart_campaign.sh --model openpilot --status
# two GPUs, five workers on each, four routes per worker, refilled until done
tools/benchmarks/bench2drive/restart_campaign.sh --model openpilot --workers 5 \
    --cards 0:0,1:2 --batch 4 --keep
# also serve the dashboard (tools/benchmarks/bench2drive/dashboard.py); --dashboard-root must
# contain {runs}, because live frames are served by path relative to it
tools/benchmarks/bench2drive/restart_campaign.sh --model openpilot --workers 5 \
    --dashboard-root /path/to/experiment --expert /path/to/expert [--features analysis.csv]
```

It starts, each in its own session so it outlives the shell, only what is not
already running:

| Piece | What it does |
|---|---|
| `campaign guard` | kills an evaluator that can no longer finish -- its log silent 15 min (a driving route logs every ~0.3 s), or its CARLA gone for 2 min -- so the worker records the route FAILED and moves on instead of waiting out `per_route_timeout_s` |
| `campaign launch` | every route with no scored attempt under `{runs}/bench2drive/<model>/` (any run id) and not queued in an alive worker, sorted and dealt longest-expected-first to the free worker slots; each worker is a fresh `paddock run --scene <its routes>` with a copy of the site config whose CARLA / traffic-manager ports sit 150 above the previous slot's, and its own node port base. A route set aside for every model (*Routes set aside*) is never dealt, unless `--only` names it |
| `--tries` | failed attempts after which a route is not dealt again (3 by default). Only an attempt that left a `failure.json` with the model's node still answering counts: a cut-off attempt says nothing about the route, and one failed with the node gone failed the node. `campaign status` lists each route given up on with why every attempt failed, and whose failure it was; `--only` deals it again |
| `--batch` | at most this many routes to each new worker, longest expected first, so the last hours are not one long queue in one slot while the others stand idle |
| `--cards` | `CUDA:VULKAN` index pairs, one per GPU: `--workers` workers on each. A worker's config copy gets the card's `gpu_rank` and its node the card's `CUDA_VISIBLE_DEVICES`. CARLA picks its card by Vulkan index, which is not the CUDA one when a software renderer (Mesa's llvmpipe) is listed between two GPUs: `vulkaninfo --summary` shows the order |
| `--keep` | `campaign keep`: the same launch every five minutes until nothing is left and no worker is alive, so slots that free up are filled to the end. With no worker alive it first stops what a worker killed hard leaves behind (an evaluator and its CARLA, a model node holding GPU memory, each only once the run that started it is gone). It stops after three launches in a row that drove nothing. Launches deal under a lock, so a restart beside a keeper deals nothing twice; `campaign stop` stops the keeper first, then the workers |
| `--held` | routes driven last, by one worker, once everything else has scored and no worker is alive |
| `--rebalance` | stops the alive workers first (their current routes are driven again) and deals everything left anew |
| `--dashboard-root` | the per-route video dashboard, on 127.0.0.1 |

**Give each sweep its own runs root** (`[roots] runs` in a copy of the site
config). `launch` counts a route as done when any run under
`{runs}/bench2drive/<model>/` scored it, whatever settings that run was made
under, and `paddock ingest` pools the latest scored attempt per route: on a
root shared with runs started by hand, or with the gate's Bench2Drive lane, a
route one of those scored is never driven by the sweep, and its score is pooled
in with the sweep's.

The expected cost of a route is the mean wall time of its scenario's finished
routes in the same sweep, so a resumed sweep is dealt by what its scenarios
actually cost: a car that stops behind an obstacle rides the scenario timeout or
the tick cap (the blocked test is switched off while it "waits for a gap"),
which is ~30 minutes against ~5 for a route it completes.

Two failure modes this exists for, both met on a 220-route sweep at one site:

* **A CARLA that dies mid-route does not end it.** CARLA stopped delivering
  sensor data ("A sensor took too long to send their data"), or crashed (its
  crash handler logs `Signal=11`); the evaluator then deadlocked in its own
  shutdown, logging a "failed to destroy actor" line every 600 s, so the worker
  sat idle for the full 90-minute route timeout. The guard's second test -- the
  CARLA on the port the evaluator logged is gone -- catches the case silence
  alone never would. The guard writes its reason into the route's folder
  (`guard.json`) before it kills, so the attempt's `failure.json` says why.
* **A route that crashes CARLA crashes it every time.** Upstream's evaluator
  then ran `ps | grep -graphicsadapter=<rank> | kill -9`, every worker's CARLA
  on that GPU; with patch `0001`, which preflight requires (see *Shared-machine
  behaviour*), it kills only its own. Such a route used to be dealt again on
  every launch while it had no score. Now `--tries` gives up on it, and
  `campaign status` says whether it is a candidate for the routes set aside for
  every model. At that site route 23695 (Town13 `InterurbanAdvancedActorFlow`)
  crashed CARLA on all seven attempts, and 23708 (Town12) on two before one
  scored. 23695 is now among the routes set aside (*Routes set aside*, below).

Worker configs, logs (`logs/worker<slot>.log`) and a launch history
(`workers.json`) live in `{runs}/bench2drive/_campaign/<model>/`. Every attempt
lands under `{runs}/bench2drive/<model>/<run_id>/` as usual, so the dashboard,
the analysis tools and `paddock ingest` (below, which takes the latest scored
attempt per route) see one sweep however many launches it took.

## Pooling recorded routes into a run (`paddock ingest`)

A Bench2Drive campaign is rarely one process: a route is re-run after a crash,
an expansion set is driven a week later, half a sweep runs on a second box. The
recordings are per route, so the pooled run that a leaderboard row needs is
assembled afterwards, by `paddock ingest --all` from `[[ingest.bench2drive]]`:

```toml
[[ingest.bench2drive]]                      # an array of tables: one block per run
model  = "drivejepa"
runs   = "/path/to/paddock-runs/bench2drive/drivejepa"   # or a list of roots
label  = "pooled50"
routes = ["1711", "1852"]                   # optional, or "all"; default: every route found
notes  = "24 routes from the 03-04 Sep campaign, 26 from the 09 Sep expansion"

[ingest.bench2drive.model_env]              # recorded in config, over what ran
PADDOCK_CV_SPEED_M_S = "6"

[ingest.bench2drive.setups]                 # recording setup -> route ids
assisted = ["1711"]
```

What it guarantees, and what each key is for:

| | |
|---|---|
| `model` | checked against the `model` in each source run's own `run.json`. A route recorded for another model is refused, so `runs` pointed one component too high cannot pool two models into one row |
| `runs` | one root or several. Everything below them is walked: `<run_id>/<route>-<Town>-<Scenario>/results.json` |
| `routes` | the route subset to score, or `"all"`: every route of the site's routes file. It selects what is scored, not what is seen: a route attempted and never scored is recorded in `config.routes_never_scored` either way, with its `failure.json`'s reason when it has one. A route set aside for every model is neither expected nor lost: its id goes in `config.routes_set_aside` and its reason in the notes. Left out, the expected routes are the ones the trees hold, so a full-set pool says `"all"`: a route a sweep never drove is then reported, and a set aside one still named |
| `label` | the run id is `<label>-<route hash>-<config hash>`. The config hash is why five constant-velocity speed bands over the same 50 routes are five directories and not one overwritten one |
| `model_env` | recorded in `config.model_env`, layered over what the source runs recorded. For the CV baseline it is the only machine-readable statement of which speed band a row is |
| `setups` | the configuration each route was actually driven under, aggregated into `metrics.json`'s `by_group`. A run pooling more than one is written `valid: false` — its mean is not a measurement — and `paddock report` lists it as excluded instead of ranking it |
| `tracked` | records in `results/`, each named `"bench2drive/<model>/<run_id>"` as the store keeps it. Each record's `upstream_scores.json` supplies the routes that no run under `runs` scored (*Routes from a record made at another site*, below). `runs` may be left out when every route comes from a record |

Per route the ingest keeps the latest run id whose `results.json` *scores*: a
crashed attempt never shadows its rerun, because `parse_results` refuses a route
that did not run (see *What does not score*). `routes_file`, `waypoint_dt`,
`model_env` and the contributing sites are read from the harness's own `run.json`
(or the older `run_config.json`) beside the route folders rather than typed into
the ingest, and `config.source_config_read` says how many source runs kept one.
So is `declared_env`, the model's own `model.yaml` env. Source runs that recorded
different ones, or a mix of runs that recorded one and runs from before it was
recorded (21 Oct 2026), are pooled `valid: false` with a note: two settings of the model
behind one mean, the same reason as two recording setups. So is `infer_hz`, how
often the node was asked for a plan, judged from what the runs recorded: the pool
ranks at the rate the model's `model.yaml` declared for them (`planning_hz`). It
does not rank at the host's `PADDOCK_INFER_HZ` in its place, at two rates, or at a
rate not known because a run kept no config. A run that recorded no rate was asked
every tick; before 23 Oct 2026, a rate set by hand reached the record only as
`PADDOCK_INFER_HZ` in `model_env`, and such a pool does not rank either.
Aggregates are recomputed by the store from the per-route metrics; nothing is
transcribed from a report.

### Routes from a record made at another site

Sometimes a record is pooled at a site whose raw `results.json` files never leave it, and
the routes it is missing are driven here. Its routes can still join a pool here, from the
rows of the record's `upstream_scores.json` (*Efficiency and comfort*). That file is
tracked beside the record, and it holds each route's driving score, route completion,
infraction penalty and infraction counts, as read from the route's `results.json`. It also
holds the reason, if any, the early stop ended the route.

```toml
[[ingest.bench2drive]]
model   = "alpamayo15"
runs    = "/path/to/paddock-runs/bench2drive/alpamayo15"   # the routes driven here
label   = "full220"
routes  = "all"
tracked = ["bench2drive/alpamayo15/full220-836dda734659a86c-f81033"]
```

For each route, a route that scored under `runs` is used. Otherwise the route is taken
from the record that holds it; a route held by two records, and scored by no run here,
is refused. Each row is measured by the same code as a `results.json`
(`harness.parse_checkpoint` and `harness.stop_shares`), so the route's metrics are the
ones the raw file would give, with one exception. `duration_s` is the evaluator's
wall-clock time, and the rows do not hold it, so a route taken from a record carries
`null` there and `metrics.json` counts it in `duration_s.n_missing`. That is how a route
reused by `--resume` is counted. Wall-clock time is not a measurement of the drive, but the
leaderboard prints its mean: for a pool that took routes from a record, that mean is over the
routes driven here only (4 of 220 for each of the four two-site records), and
`duration_s.n_missing` says how many it leaves out.

That is exact only when the rows describe the record completely, so the ingest refuses,
by name, a record that has any of these problems:

| refused | because |
|---|---|
| no `upstream_scores.json` | nothing holds its routes' rows. `python -m tools.benchmarks.bench2drive.upstream_scores` writes it, at the site where the raw results are |
| rows that are not the record's own | a row count or route set (`dataset.sequences_sha256`) that differs from the record's, or a `record` or `model` field that names another record |
| `n_runs` not pinned to 1 or `n_crashed` not pinned to 0 in its `metrics.json` | a row holds only the first record of its route, so it describes the route only when every route had one scored repetition and none that crashed |
| `ended_*` blocks that some routes lack | a row's `ended_early: null` means either that the route went to Bench2Drive's own end or that it had no `early_stop.json`. Only blocks present for every route, or absent for every route, say which |
| a row with a crashed status | it is not a measurement, as in a `results.json` |
| rows that do not reproduce its `metrics.json` | the rows, aggregated as the store aggregates them, must give every block of the record's `metrics.json` and of its `by_split` except `duration_s` |

Otherwise the record counts as one more source run. Its `config` goes through every
agreement check above: the early stop, `declared_env`, the camera rig, `infer_hz`,
`observe_hz` and `model_env`. As between two runs, `routes_file` and `waypoint_dt` that
disagree are recorded as a list, and this does not by itself stop the pool from ranking.
A record that does not rank (`valid: false`) stops the pool from ranking too. Two things
are read differently:

- A record pooled before #175 holds its `declared_env` as `scrub()` then cut it, the directories after a
  template variable dropped (`{weights}/meteor/x.onnx` stored as `{weights}x.onnx`, #173). When it is
  exactly the runs' `declared_env` through that cut, it is the same `model.yaml` env: the runs' whole
  paths are recorded and the notes say so. Any other difference is two settings, as between runs.
- A record superseded by a pool of its own rows (`paddock supersede ... --by <the pool>`, a run whose
  `config.source_records` names it) still supplies its rows: pooling again gives the same run, and a pool
  under another config (a route driven again, a new label) still ranks. Superseded by any other run, it
  stops the pool ranking.

Every pooled route names where it came from:
- a raw run: its `native_id` gives the `run_id` and the sha256 of its `results.json`;
- a record: its `native_id` gives the `record` and the sha256 of the record's
  `upstream_scores.json`.

`config.source_records` lists each record that contributed routes, with the site that
pooled it and that file's sha256. The notes count the routes from each origin and name the
sites. A route that no run here and no record scored keeps the reason the record gave in
its own `routes_never_scored`.

Each of the four 216-route records made at `a100-gpu-vm-002` (Alpamayo 1.5, AutoE2E,
METEOR, openpilot), pooled again from its own rows, gives its own `metrics.json` exactly,
every block except `duration_s`. So does VisionPilot's 220-route record, pooled from the
rows the tool wrote for it here, compared with the same record pooled from its raw routes.
`tests/test_ingest_bench2drive_tracked.py` checks this in CI, against the four records and
against five routes whose raw files are in the repo.

The pooled record cannot be given `upstream_scores.json` of its own yet: the tool finds a
record's routes under `--runs`, and the routes taken from another record are not there.

## The 220-route protocol

Every ranked Bench2Drive number made before November 2026 is over the same 50
routes. Those cover 14 of the 44 scenario types, so none of them can be compared
with a published score over all 220. The protocol below is how a 220-route record is
made. Four of the column's nine records follow it all (OpenPilot, Alpamayo 1.5, AutoE2E,
METEOR). The other five (VisionPilot, Drive-JEPA, Qwen-Drive, UniAD, VAD) follow it but
for three rows: no early stop, so each route runs to Bench2Drive's own end; a shorter
route timeout (5400 s, 10800 s for UniAD and VAD under GPU contention); and the label
`pooled220` for the first three. *Bench2Drive — 220 routes* says which is which.

| | |
|---|---|
| routes | every route of `bench2drive220.xml` but the ones set aside for every model (below) |
| rate | the model's own: its `planning_hz`, or every 20 Hz tick when it declares none |
| inputs | paddock's camera rig, and no site value for anything the model's `model.yaml` declares |
| early stop | `stop_stuck_s = "30"` and `stop_expert_factor = "4"`, with `expert` the summaries of Think2Drive's drives; no `stop_on_collision` (*Ending routes early*) |
| route timeout | `per_route_timeout_s = 14400`, which covers a slow model's longest route on a shared GPU |
| attempts | three per route: `campaign --tries 3`, the default |
| the record | `paddock ingest` with `routes = "all"` and `label = "full220"` |
| Bench2Drive's own scores | `python -m tools.benchmarks.bench2drive.upstream_scores` on the record, with the config that pooled it, writes `upstream_scores.json` beside it (*Efficiency and comfort*) |

Think2Drive's drives come from `python -m tools.benchmarks.bench2drive.expert
fetch --out <dir>` and then `summarize --out <dir>`: 211 routes have one. The other
nine get the stuck rule alone, and every run names them in `early_stop.no_expert`.
Give every model the same directory. A run records which routes had no time
budget, not what the budgets were.

**A record is always the ingest's pool,** even of a sweep that ran as one
`paddock run`. A direct run names its samples `bench2drive/<route>/<scenario>`, and
the ingest names them `bench2drive/<route>-<Town>-<Scenario>`, so the two land in
different tables of `paddock report` even over the same routes.

**Keep every sweep's per-route results** (`{runs}/bench2drive/<model>/`) until the
220-route column is final. When a route joins the list below, every model's record
is pooled again from them, never edited.

Each mean is over the routes not set aside. Bench2Drive's own `merge_route_json.py`
divides by 220 and counts a missing route as 0, so its figure for the same drives
is lower by the share of routes set aside.

### Routes set aside

A route is set aside for every model when the simulator fails on it on every
attempt. On 11715 it fails whichever model drives. On 3800, 23695 and 24071 it
failed on every attempt Alpamayo 1.5 made, each time at about the same point of the
route; the other models' drives ended before that point, so their scores there are of
drives that Alpamayo 1.5 could not finish. Either way the route measures no model, and
a mean with it for one model and without it for another is not over the same routes.
Poor driving is
never a reason: a route the car is blocked on, deviates from, times out on or has
ended early is scored. Neither is a failure of the model's own node (an HTTP 500,
running out of memory): that is the model's to fix.

A route joins the list after three attempts whose `failure.json` each put the
failure on the simulator, with the evidence here. The list is `SET_ASIDE` in
`harness.py`:

- the harness drives a listed route only when `--scene` names it, and a run that
  does is not a score;
- the campaign deals one only when `--only` names it, to see whether it still fails;
- the ingest leaves it out of the pool, names it in `config.routes_set_aside`, and
  gives the reason in the notes.

No route is set aside at present.

Route 11715 (Town12 EnterActorFlow) was the first, from #159. CARLA crashed with signal 11 about
54 s in, on every attempt, whichever model drove: five attempts at one site (7–8 Oct 2026,
openpilot), nine at another under three stacks. The client's traceback lands in
`route_scenario.spawn_parked_vehicles` only because that is its first call to the server after the
crash. Under gdb, with CARLA's own `CarlaUE4-Linux-Shipping.debug`, the server's stack is

    ASensor::EndPlay                                  Sensor.cpp:120
    AActor::Destroy  <- FCarlaActor::PutActorToSleep (the car's attached sensor)
    UCarlaEpisode::PutActorToSleep
    ALargeMapManager::ConvertActiveToDormantActors    LargeMapManager.cpp:817

The evaluator sets `actor_active_distance = 650`, and a large map puts an actor that far from the hero
to sleep with what is attached to it. `ActorFlow` attaches a collision sensor to every flow car; on
11715 the cars from one source never turn towards their sink and drive straight on, and about 50 s
later the first is 650 m away. Patch `0003` removes such a car at 600 m, sensor first, as the sink
removes one (patches/README.md), and preflight refuses a checkout without it. Destroying only the
sensor does not help: an A/B test with a scripted ego crashed at 56.7 s unpatched and with the sensor
alone released, and ran clean to the route's end with the patch. With it, 11715 scores for
Drive-JEPA, Qwen-Drive and VisionPilot, the three models of the 220-route sweep (8 Nov 2026).

The same crash, once the ego falls far enough behind the flow, ended route 11755 (Town12
EnterActorFlow) for every model and five Town13 flow routes (3785, 3800, 23695, 24041, 24071) on
all three of Drive-JEPA's attempts. Those were never set aside; with the patch they score too. Each
removal is printed in `evaluator.log` (`ActorFlow: removed flow car ...`), so a run shows whether
the patch changed anything in it.

Routes 3800, 23695 and 24071 (Town13) crashed CARLA the same way at another site, on every attempt
Alpamayo 1.5 made at its declared 10 Hz (9 Nov 2026), and the four 216-route records made there set
them and 11715 aside. With patch 0003 the four routes scored for Alpamayo 1.5, AutoE2E, METEOR and
openpilot here (12 Nov 2026), and those records were pooled again over all 220 (*Bench2Drive — 220
routes*). The patch removed a flow car on Alpamayo 1.5's 3800 and 23695 and AutoE2E's 23695 and 24071.

## Shared-machine behaviour

- The evaluator is started in its own session and, on a timeout, that session
  is killed. CARLA runs in *another* session (the evaluator's doing) and is
  found by the `-carla-rpc-port=<port>` token in its command line — the port the
  evaluator printed, not the one requested — and killed; the port is then
  polled free before the next route. Nothing is killed by process name.
- Upstream, on `Simulation crashed` the evaluator runs
  `ps | grep -graphicsadapter=<gpu_rank> | kill -9`, which kills every CARLA on
  that GPU index that its user can signal: on a one-GPU box, every parallel
  sweep worker and gate lane of that user, and every job under a shared account.
  Patch `0001` makes it kill only its own server's process group. Preflight
  refuses an evaluator without both patches (`patches/README.md`).
- The node log (`<model>_node.log` in the run dir) now carries the model's
  load/ready lines and a heartbeat every 100 `/infer` calls with mean latency
  and how far the returned plan reaches. A node that answers but never plans
  motion — a plan whose first waypoint stays at the origin for a whole route —
  is what "blocked at exactly 60 s with brake held" looks like from CARLA's
  side, and it is now visible from the node's.
- Recording is off by default: a JPEG per camera per tick, a 512² BEV render per
  tick and a CSV flush, inside the synchronous tick. Measured ~100 KB a tick on
  paddock's rig (59 routes, 8,077 ticks): ~22 GB for 220 routes of 1,000 ticks,
  ~90 GB if every route rode the 4000-tick cap. The other rigs' larger frames
  make it ~280 KB a tick (`bench2drive`) and ~390 KB (`kitscenes`), one route
  each. `record_inputs` adds ~2.5–3 MB a tick on paddock's rig, for a few routes.

## Notes

- One model-agnostic agent (`agent.py`) serves every model. It renders exactly
  the cameras the model declares and calls the node; both come from `PADDOCK_*`
  variables the harness sets. It runs inside the CARLA-client interpreter with
  paddock's source on `PYTHONPATH`, and imports the wire contract (`Command`,
  canbus offsets, image encoding, `Trajectory` validation) from
  `paddock.policy.protocol` rather than restating it — so a NaN from a mis-warmed
  model is rejected in the agent, not handed to CARLA as a steer value.
- `pid.py` is the TCP dual-PID (lateral PID on the heading to a 4 m aim point,
  longitudinal PID on the speed error, gains 1.25/0.75/0.3 and 5.0/0.5/1.0),
  the same law Bench2DriveZoo's UniAD/VAD agents drive with. It lives here
  because the Bench2Drive checkout does not ship it and a control law under a
  score should be pinned where a change to it shows up in a diff.
- Bench2Drive is a real→sim transfer test: models trained on real data (nuScenes /
  NAVSIM) are out of distribution on CARLA frames, so expect them to drive partway
  and slow. A slow model (Alpamayo ~0.05× real-time) rides the per-route timeout.

## Verification status

| Claim | Evidence | Strength |
|---|---|---|
| `results.json → metrics` reproduces what CARLA recorded | golden test on a real 0.0.4 record (route 1773: 36.0 / 100 / 0.36) | **strong** |
| crash statuses fail the episode, poor outcomes score | status strings read from `statistics_manager.py` at 7ec25d1; parametrised test over all of them | **strong** |
| evaluator flags, exit codes, checkpoint-at-startup, CARLA port and session | read from `leaderboard_evaluator.py` at 7ec25d1; launch path tested against a stand-in evaluator (`tests/test_harness.py`) | **strong** for the harness, argued for the real evaluator |
| `agent.py` imports and runs its control path in the CARLA-client env | imported and exercised in the site's `b2d` env (Python 3.8, 0.9.15 egg) without a server | moderate |
| the environment `paddock setup --bench bench2drive` builds can run the evaluator | built on one machine on 10 Nov 2026: preflight passes with it, and it imports the evaluator, all 37 scenario modules, the agent and both scorers; no route has been driven with it yet | moderate |
| a model drives a route end to end through paddock | openpilot and VisionPilot completed routes (DS 100) through this adapter at one site; frames were at Low quality (see *Render quality*) and the run predates the crash-status and repetition handling above | moderate |
| `metric_info.json` matches what the upstream tool reads | field names and layout taken from `get_metric_info` and `efficiency_smoothness_benchmark.read_from_json` at 7ec25d1; fed through the tool end to end for openpilot's 220-route record (`full220-836dda734659a86c-2803bd`): `efficiency_smoothness_benchmark.py` read all 216 routes' files and gave comfort 40.88%, the figure in *Bench2Drive — 220 routes*, both through `upstream_scores` and run on its own | **strong** |
| crashed repetitions are dropped, not averaged | unit-tested over crashed, blocked and all-crashed triples | **strong** |
| an edited CARLA launch line is refused | unit-tested against a stub evaluator with and without the flag | **strong** |
| `--resume` reuses scored routes and drives the rest | unit-tested (scored, killed, torn, all-crashed, short of repetitions); on a real interrupted sweep it reused the 34 scored routes and drove the other 185 | **strong** |
| `campaign` deals what is left and the guard frees hung workers | selection, dealing, per-slot config and `--held` unit-tested (`tests/test_campaign.py`); the process side used on one 220-route sweep, where the guard freed two evaluators whose CARLA had died | moderate |
| `--tries`, `--batch`, `--cards` and `keep` deal as described | unit-tested: tries counted from failure records only, batches capped per worker, each new worker's `gpu_rank` and `CUDA_VISIBLE_DEVICES` by card, the launch lock, orphans known by their parent, `keep` settling and stopping; the process side is argued until a full sweep has used it | moderate |
| a failed attempt names its cause in `failure.json` | golden test on route 11715's real `evaluator.log` (CARLA's `Signal=11` at 53.65 s, read however the attempt ended); each kind tested against a stand-in evaluator | **strong** for the parse; argued for every way a real evaluator can fail |
| a route set aside is in no mean and is named | unit-tested in the harness (not driven unless named, not a subset), the campaign (never dealt) and the ingest (out of the pool, in `routes_set_aside`, still valid) | **strong** |
| the calibration the agent sends is each camera's CARLA mount in paddock's frames | `tests/test_calibration.py` runs the agent's own `setup()` for every camera of every rig, against the conversion written out one frame change at a time, the pinhole of the rendered view, a road point on the ego's left landing left of centre, and one 5 m to its left in front of the left cameras and behind the right ones; carla and the HTTP session are stand-ins, and 6 of its 10 tests fail with the agent's y-flip removed, the side-camera ones among them | **strong** for the formula; not compared with a live CARLA's matrices |

## Protocol details

What every run here depends on, beyond the leaderboard's own rules.

* **Flow cars are removed 600 m from the hero** (patch `0003`, *Routes set aside*). Unpatched,
  CARLA crashes with signal 11 when a large map puts a flow car with a collision sensor to sleep,
  which is why route 11715 was set aside until 8 Nov 2026. The removal is printed in each route's
  `evaluator.log`.
* **Wire format:** the agent now sends `speed_limit` (m/s, from
  `hero.get_speed_limit()`) and the next junction maneuver as `nav_maneuver` /
  `nav_distance_m` (walked forward on the 1 m world plan). Both optional; only
  VisionPilot (set-speed) and Alpamayo (navigation text) read them. The next
  lane change on that plan goes beside them, as `nav_lane_change` (`"LEFT"` /
  `"RIGHT"`, else null) and `nav_lane_change_m`: the 4-way command sends a lane
  change as STRAIGHT and loses its side (`navigation.py`). Also optional; only
  openpilot reads it, under `PADDOCK_OPENPILOT_DESIRE=route`.
* **Timeouts:** `PADDOCK_INFER_TIMEOUT_S` (default 120) raises the per-tick
  HTTP timeout; heavy nodes under GPU contention need 600. Use
  `per_route_timeout_s = 14400` or more for slow models.
* **openpilot** runs with its comma-three rig (`CAM_OP_ROAD` 1928×1208 fov 40
  → `img`, `CAM_OP_WIDE` fov 119 → `big_img`; warp verified pixel-exact) and a
  reproduction of openpilot 0.11.2's longitudinal planner
  (`PADDOCK_OPENPILOT_NATIVE_LONG=1`, declared in its `model.yaml`, so no site
  setting is needed; `PADDOCK_OPENPILOT_MODE=experimental`).
  Its model does not launch from standstill without a driver; the
  driver-resume rule (`PADDOCK_OPENPILOT_RESUME_S=3.0`: stopped 3 s, no lead →
  the e2e candidate is dropped until 1 m/s) is logged as `resume` in log.csv
  and every route is scored twice: **unassisted** (frozen at the first nudge,
  as if blocked there) and **assisted \*** (the full run). Tally the two from a
  finished run's own `results.json` + `log.csv`:
  `python -m paddock.adapters.benchmarks.bench2drive.tally <run_dir> --routes-xml <repo>/leaderboard/data/bench2drive220.xml`.
* **VisionPilot** cruises at the posted limit (its NeuroNCAP latch pinned it at
  1 m/s) and runs on the CUDA provider with two threads.
* **Alpamayo** receives the route as its navigation text ("Turn left in 37m")
  and samples with the reference notebook's settings.
* **Alpamayo 2 Edge** receives the same sentence and reads five of paddock's
  cameras plus a telephoto crop of the front one, at its declared 10 Hz. It plans
  64 points 0.1 s apart, and the controller follows every fifth, its points at 0.5
  to 3 s ([alpamayo2edge.md](../models/alpamayo2edge.md#how-a-bench2drive-route-becomes-that-input)).
* **Drive-JEPA** is the released NAVSIM-v2 checkpoint transferred zero-shot to
  CARLA. The paper's Bench2Drive result (DS 64.52) comes from a
  Bench2Drive-trained variant whose configs are in the repo but whose data
  pipeline, agent and checkpoint are unreleased; do not compare.
* **Official metrics beyond DS:** success as `tools/merge_route_json.py` counts it
  (Completed and no infraction except min-speed), and
  `tools/efficiency_smoothness_benchmark.py` on the per-tick `metric_info`
  the agent writes (needs scipy in the CARLA-client interpreter, as
  `upstream_scores` does: *Efficiency and comfort*).

Earlier results on a 24-route set (5 abilities × 5 routes, minus 11715), 04–06
Sep 2026, one run per route. These runs are not in `results/`, so the table
cannot be re-checked from this repository; the 50-route runs below replace it.

| model | DS | RC | Success | Efficiency | Smoothness | penalised events |
|---|---|---|---|---|---|---|
| Drive-JEPA (NAVSIM ckpt, zero-shot) | 31.11 | 40.4 | 0.0 % | 98.4 | 0.653 | 19 |
| VisionPilot | 49.85 | 75.5 | 25.0 % | 175.5 | 0.310 | 34 |
| Alpamayo 1.5 (nav) | 44.58 | 73.4 | 0.0 % | 180.7 | 0.598 | 34 |
| openpilot, no nudge | 30.09 | 30.8 | 12.5 % | — | — | 1 (+17 blocked) |
| openpilot, with nudge \* | 53.62 | 66.8 | 29.2 % | 171.6 | 0.410 | 21 |

## Support-matrix results

The per-metric results behind this benchmark's column in the
[README's support matrix](../../README.md#support-matrix), and the notes on its
cells. Each note below starts with the mark it explains. Marks about a model
rather than this benchmark (∗ ◊ ◇ ✦ ✧) are explained in
[What these models are](../models/comparison.md#notes-on-the-models).

### Notes on the matrix cells

The matrix's Bench2Drive column is the 220-route records (*Bench2Drive — 220 routes*,
below), each cell its model's own rate. The ◆, ※ and ♣ notes and the 50-route figures in
this section describe the 50-route column it replaced, and are kept as that column's record.

◆ Historical Bench2Drive mean driving score on 24 routes (04–06 Sep 2026),
one run per route; route 11715 was excluded after CARLA crashes. These are
driving scores, not per-ability scores. OpenPilot ≈ is the **unassisted
pre-resume estimate**, reconstructed from the assisted recordings: 16 routes
are censored before intervention and eight had no intervention. It is not a
separate unassisted sweep, and the support matrix no longer shows it: OpenPilot's
cell is now its valid 50-route run (below). The historical OpenPilot scores predate later
controller fixes. The assisted and expansion recordings are reported
separately in [OpenPilot, by recording set](#openpilot-by-recording-set); they are
never pooled into one mean. See [Bench2Drive protocol](bench2drive.md).

VisionPilot's 50-route cell was its 20 Hz run over **all 50 routes**, 47.82
([run](../../results/bench2drive/visionpilot/pooled50-40c29d24c37d542a-d94009/run.json)):
the historical 24 (49.85, 03–04 Sep) and the 26 expansion routes (45.95, 09 Sep),
with the set-speed latch fix in place for both.

※ Bench2Drive driving score at the model's **native inference rate** — Drive-JEPA
and Qwen-Drive replan at 2 Hz, Alpamayo 1.5 at 10 Hz — over the 50-route set,
18–20 Sep 2026. Alpamayo 1.5 and Qwen-Drive are means over 49 routes: route 3800
crashes CARLA for both at their native rate and is reported as never scored, not
as a zero. Every other cell in this column but AutoE2E's (☉) and METEOR's (below) is driven at 20 Hz, one inference per
simulator tick; OpenPilot's native rate *is* 20 Hz, and VisionPilot was not
re-run. So the ※ cells are driven at a different rate from the ◆ cells, and are
ranked against them all the same, at each model's own rate. At 20 Hz the same three scored Alpamayo 1.5 44.58 and
Drive-JEPA 31.11 (24 routes, ◆) and Qwen-Drive 12.92 (50 routes). Drive-JEPA uses
its released NAVSIM-v2 checkpoint zero-shot in CARLA. `paddock ingest` writes all three `valid: true`. They rank on
the [leaderboard](../leaderboard.md) too. Per-route detail and the 20 Hz comparison are in
[Native inference rate](#native-inference-rate--three-models-re-driven).

♣ The Bench2Drive baseline uses a **fixed 3 m/s target**, with straight ego-frame
waypoints and the shared controller; actual vehicle speed can differ. nuScenes
constant velocity instead extrapolates the recorded ego velocity. 48.31 is that
3 m/s target over all 50 routes (47.94 on the historical 24); the whole speed sweep, and why the
50-route table shows 40.39, is in
[Constant velocity — the speed sweep](#constant-velocity--the-speed-sweep).

✦ Bench2Drive constant velocity is a do-nothing floor: "constant velocity" means holding the current speed, and every route starts from a standstill, so the baseline holds zero and never departs -- blocked after 60 s, driving score 0 on every route (confirmed on 3 routes, structural for all 24). Unlike nuScenes, where the logged ego is already moving, it is not an informative baseline in closed loop.

☉ AutoE2E's cell, 15.30, is its mean driving score over the 50 routes with its
own inputs, the measured ego history and the route raster, asked for a plan at the
10 Hz its `model.yaml` declares
([run](../../results/bench2drive/autoe2e/pooled50-40c29d24c37d542a-cc7a9c/run.json),
`valid: true`): route completion 26.37 %, infraction penalty 0.60. A route ends
after 30 s without 3 m of progress or at 4x the expert's time, and is scored as a
failed drive: 42 of the 50 ended on the first rule, 1 on the second. The rows
without the early stop drove every route to Bench2Drive's own end; the cell
ranks all the same, as a run under these rules does
([Ending routes early](#ending-routes-early)), and AutoE2E is
left out of the 50-route table below, whose infraction counts depend on how long
each route ran. Fed a
steady straight past and no route instead, which are not upstream's inputs, and
stopped at its first collision, it scored 37.74 on the same routes
([run](../../results/bench2drive/autoe2e/pooled50-steady-noroute-40c29d24c37d542a-8d26e9/run.json),
`valid: false`); why that past helps is in [the model's deep dive](../models/autoe2e.md).

METEOR's cell, 1.05, is its mean driving score over the 50 routes: TIER IV's
released ONNX as shipped, through paddock's six cameras in six of its eight slots
and with no driving command, which the released graph has no input for, asked for
a plan at the 5 Hz its `model.yaml` declares
([run](../../results/bench2drive/meteor/pooled50-40c29d24c37d542a-867d57/run.json),
`valid: true`): route completion 6.30 %, infraction penalty 0.90, under AutoE2E's
early-stop rules, and like AutoE2E's the cell ranks. On 43 of the 50 routes the
car never leaves the start. Standing still, METEOR plans a 3 s path that ends a
median 0.17 m ahead, and its own
acceleration output is negative, so the shared controller, which brakes when a
plan asks for less than 0.4 m/s, holds the brake until a rule ends the route: the
stuck rule at 30 s on 30 of them, the over-time rule on 1, and Bench2Drive's own
blocked test at 60 s on the 12 that start about 30 m short of a red light, which
pauses the stuck clock. On the 7 routes it drives, it collides on every one. Like
AutoE2E, it is left out of the 50-route table below. Detail in
[meteor.md](../models/meteor.md#reference-numbers).

OpenPilot's cell, 47.52, is its mean driving score over the 50 routes: comma's
`driving_supercombo` through its comma-three camera pair, asked every tick, with
openpilot's own longitudinal planner and its driver-resume nudge, both declared in
its `model.yaml`
([run](../../results/bench2drive/openpilot/pooled50-40c29d24c37d542a-c7d2b2/run.json),
`valid: true`): route completion 62.44 %, infraction penalty 0.78, under AutoE2E's
early-stop rules, which ended 19 routes on the stuck rule and 5 on the time budget.
The nudge stands in for a driver pressing resume once the car has stood 3 s with
no lead, so the cell is marked P; like AutoE2E's and METEOR's, it ranks. It
replaces the unassisted estimate ◆
(30.09), a reconstruction from the September recordings, whose 50-route mean the
table below still withholds.

### Bench2Drive — 220 routes

All 220 routes of `bench2drive220.xml`, every route scored, on CARLA 0.9.15 (patch 0003 in the evaluator wherever a
route needed it: *Patch 0003* below), each model at
its own rate. Each record is `paddock ingest`'s pool (`routes = "all"`); the support matrix's Bench2Drive column.

| Model | Rate | Ends early | DS ↑ | RC ↑ (%) | Infraction penalty ↑ | With collision ↓ (%) | Record |
|---|---|---|---:|---:|---:|---:|---|
| HiP-AD (driven as its own agent) | every tick | no | 83.91 | 95.09 | 0.880 | 20.91 | [`pooled220-86aa45e768a29a64-cd79d0`](../../results/bench2drive/hipad/pooled220-86aa45e768a29a64-cd79d0/run.json) |
| SimLingo (P) | every tick | no | 81.35 | 96.72 | 0.842 | 32.27 | [`pooled220-86aa45e768a29a64-cfd28f`](../../results/bench2drive/simlingo/pooled220-86aa45e768a29a64-cfd28f/run.json) |
| VisionPilot | every tick | no | 46.10 | 66.04 | 0.650 | 52.27 | [`pooled220-86aa45e768a29a64-9f3c17`](../../results/bench2drive/visionpilot/pooled220-86aa45e768a29a64-9f3c17/run.json) |
| OpenPilot (P) | every tick | yes | 43.87 | 55.96 | 0.811 | 23.18 | [`full220-86aa45e768a29a64-102db6`](../../results/bench2drive/openpilot/full220-86aa45e768a29a64-102db6/run.json) |
| Constant velocity (a fixed 3 m/s target, straight ahead) | every tick | no | 41.43 | 62.99 | 0.642 | 52.73 | [`full220-3mps-86aa45e768a29a64-c8f3e4`](../../results/bench2drive/constant_velocity/full220-3mps-86aa45e768a29a64-c8f3e4/run.json) |
| Drive-JEPA (released NAVSIM v2 checkpoint, zero-shot) | 2 Hz | no | 40.74 | 52.67 | 0.827 | 24.09 | [`pooled220-86aa45e768a29a64-1507a1`](../../results/bench2drive/drivejepa/pooled220-86aa45e768a29a64-1507a1/run.json) |
| Alpamayo 1.5 | 10 Hz | yes | 38.22 | 56.77 | 0.744 | 40.00 | [`full220-86aa45e768a29a64-600411`](../../results/bench2drive/alpamayo15/full220-86aa45e768a29a64-600411/run.json) |
| Qwen-Drive, frames every 0.1 s between plans | 2 Hz | no | 27.41 | 61.70 | 0.467 | 78.64 | [`pooled220-86aa45e768a29a64-a23127`](../../results/bench2drive/qwendrive/pooled220-86aa45e768a29a64-a23127/run.json) |
| UniAD (1.0 base, nuScenes-trained, zero-shot) | 2 Hz | no | 16.23 | 41.61 | 0.422 | 84.55 | [`full220-86aa45e768a29a64-fb1f0a`](../../results/bench2drive/uniad/full220-86aa45e768a29a64-fb1f0a/run.json) |
| VAD (base, nuScenes-trained, zero-shot) | 2 Hz | no | 15.68 | 33.64 | 0.653 | 53.18 | [`full220-caffenorm-86aa45e768a29a64-17d468`](../../results/bench2drive/vad/full220-caffenorm-86aa45e768a29a64-17d468/run.json) |
| AutoE2E | 10 Hz | yes | 14.29 | 27.72 | 0.547 | 80.00 | [`full220-86aa45e768a29a64-740c68`](../../results/bench2drive/autoe2e/full220-86aa45e768a29a64-740c68/run.json) |
| Alpamayo 2 Edge | 10 Hz | yes | 13.87 | 38.78 | 0.483 | 65.45 | [`full220-86aa45e768a29a64-ffe60a`](../../results/bench2drive/alpamayo2edge/full220-86aa45e768a29a64-ffe60a/run.json) |
| METEOR | 5 Hz | yes | 1.89 | 5.30 | 0.926 | 11.82 | [`full220-86aa45e768a29a64-2144df`](../../results/bench2drive/meteor/full220-86aa45e768a29a64-2144df/run.json) |

What to read with them:

- **Two ways of ending a route.** OpenPilot, Alpamayo 1.5, Alpamayo 2 Edge, AutoE2E and METEOR ran under the protocol above: a route
  ends 30 s after the car last made 3 m of progress, or at 4x Think2Drive's time (*Ending routes early*), and is
  scored as it stood. VisionPilot, Drive-JEPA, Qwen-Drive, UniAD, VAD, constant velocity, SimLingo and HiP-AD ran with no early stop: every route
  ran until Bench2Drive's own rules ended it (blocked, off route, out of time or finished). For the first three
  that is because their sweep began before the rule was set; UniAD and VAD (9-12 Nov) were run the same way to
  match them, constant velocity (13 Nov), SimLingo (21 Nov-2 Dec) and HiP-AD (5-7 Dec) the same way. A route's
  score can differ between the two when a car that stalls for 30 s would have moved on.
- **Two sites for five of them.** The early-stop records hold 216 routes driven at `a100-gpu-vm-002` (6-12 Nov 2026,
  Bench2Drive 7ec25d1 + patches 0001-0002), taken from each record's `upstream_scores.json` rows (*Routes from a
  record made at another site*), and routes 3800, 11715, 23695 and 24071, which that site set aside, driven here
  on 12 Nov 2026 with patch 0003 and the same recorded settings. The five 216-route records are superseded by them.
  Alpamayo 2 Edge's four ran on 14 Nov from `f873bc2`, the commit its 216 routes ran at, so that its routes share
  one `model.yaml` env: #209 later declared `ALPAMAYO2_EDGE_ABSENT_CAMERAS`, and a pool across two declared envs
  does not rank.
  OpenPilot's four routes here ran from a copy of openpilot 14 commits before the pin `555f48c5d`, with the same
  `driving_supercombo.onnx` and `modeld`; none of the 14 touches what the adapter imports.
- **Patch 0003** acted (printed `ActorFlow: removed flow car` in `evaluator.log`) on Drive-JEPA's 11755 and five
  Town13 routes and VisionPilot's 11755; UniAD's 3785, 3800, 23670, 23708 and 24041; VAD's 3785, 3800, 11755, 23658,
  23670, 23687, 23695 and 24041; constant velocity's 11755, 23695, 23708 and 24071; Alpamayo 1.5's 3800 and 23695; AutoE2E's 23695 and 24071; Alpamayo 2 Edge's 11715, 23695 and 24071; SimLingo's 23670; HiP-AD's 3800 and 23670; and on none of
  Qwen-Drive's, METEOR's or OpenPilot's. On every other route the code it adds is never reached or never acts.
- **Up to three attempts per route.** An attempt that broke in the simulator or the client was set aside and the
  route driven again; a poor drive was always kept. SimLingo's and HiP-AD's counts of attempts were not kept (below).
- **SimLingo** is the pool of one `paddock run`, `20261121T161119-f93063` (21 Nov-2 Dec 2026, this machine),
  resumed until every route scored; the pool has its scores route for route, and supersedes it so that the
  column compares one scene set. Each route counts its last scored attempt. Attempts cut off by a restart, by
  CARLA crashing (26393, 26408) or by the node stopping or answering too slowly on a busy GPU (25975, 28229)
  were driven again; each attempt reuses the route's folder, so how many attempts a route took was not kept.
  Three campaign workers started on 1 Dec were stopped before any of their routes scored, so the pool has one
  source run. It is asked every 20 Hz tick on its own 110 deg camera (`CAM_SIMLINGO`), and its 2.5 s plan is
  padded with its last position to the 3 s the controller reads (P). 26408 is long for a model at 0.02x real
  time: its first scored attempt needed the site's `per_route_timeout_s` raised from 5400 to 14400 s, a
  wall-clock cap that is not part of the run's config.
- **HiP-AD** is the pool of one `paddock run`, `20261205T034303-e7ef06` (5-7 Dec 2026, this machine, Paddock
  `6ee0602`), resumed until every route scored; the pool has its scores route for route, and supersedes it so
  that the column compares one scene set. Each route counts its last scored attempt. Attempts cut off when the
  machine's out-of-memory killer (`systemd-oomd`) stopped the run, or when a route hung until the per-route timeout (24330),
  were driven again; each attempt reuses the route's folder, so how many attempts a route took was not kept.
  It is driven as its own agent: every 20 Hz tick, its own six cameras (`CAM_HIPAD_*`), closed-loop memory,
  and the control its own PID controller computes (`bench2drive.yaml`, `docs/models/hipad.md`).
- Drive-JEPA ran with momentum-aware selection and the OpenScene crop, as its `model.yaml` declares, from an SSD
  copy of the released checkpoint (sha256 `740335c8…`, the same bytes as the declared path). VisionPilot's plan
  tail is extrapolated, as everywhere (*Notes on the matrix cells*). Qwen-Drive's frames between plans were set
  on the host in this sweep (`PADDOCK_OBSERVE_HZ=10`), which `observe_hz` now records. UniAD and VAD are the
  released nuScenes checkpoints (`uniad_base_e2e.pth`, `VAD_base.pth`) on paddock's six-camera rig; under GPU
  contention they ran at 0.009-0.05x real time, so their route timeout was 10800 s, and two routes (UniAD 2084,
  VAD 23687) finished past it while only the harness process waited (the evaluator, CARLA and the node kept driving).

**Bench2Drive's own scores, over the 216 routes driven at `a100-gpu-vm-002`.** Success, efficiency, comfort and
the abilities come from Bench2Drive's own scripts, in `upstream_scores.json` beside each of the five records
made there ([Efficiency and comfort](#efficiency-and-comfort)); a 220-route pool has no such file yet, so these
are over those 216 routes, and Bench2Drive's own tables divide DS and success by 220, a route not driven
counting as 0.

| Model | Routes | Success ↑ (%) | Efficiency ↑ | Comfort ↑ (%) | Record |
|---|---:|---:|---:|---:|---|
| OpenPilot | 216 | 10.65 | 180.59 | 40.88 | `full220-836dda734659a86c-2803bd` |
| METEOR | 216 | 0.00 | 148.74 | 95.73 | `full220-836dda734659a86c-dda00e` |
| AutoE2E | 216 | 0.00 | 219.49 | 50.46 | `full220-836dda734659a86c-63902e` |
| Alpamayo 1.5 | 216 | 2.78 | 161.32 | 51.83 | `full220-836dda734659a86c-f81033` |
| Alpamayo 2 Edge | 216 | 0.00 | 140.89 | 63.56 | `full220-836dda734659a86c-56db50` |

Bench2Drive's five abilities over the same 216 routes, in % of the routes that count towards each:

| Model | Merging ↑ | Overtaking ↑ | Emergency brake ↑ | Give way ↑ | Traffic signs ↑ | Mean ↑ |
|---|---:|---:|---:|---:|---:|---:|
| OpenPilot | 9.21 | 11.11 | 15.00 | 20.00 | 36.17 | 18.30 |
| METEOR | 0.00 | 0.00 | 0.00 | 0.00 | 3.19 | 0.64 |
| AutoE2E | 0.00 | 0.00 | 0.00 | 0.00 | 11.70 | 2.34 |
| Alpamayo 1.5 | 1.32 | 4.44 | 3.33 | 10.00 | 52.13 | 14.24 |
| Alpamayo 2 Edge | 0.00 | 0.00 | 0.00 | 0.00 | 55.32 | 11.06 |

A route counts towards an ability by its scenario, the same for every model:
Merging 76 of these routes, Overtaking 45, Emergency brake 60, Give way 10 and
Traffic signs 94 (a scenario can count towards two). A route earns its abilities
by succeeding: completed, with no infraction but a minimum-speed one. A traffic-sign
route also earns that one if the car got past its first junction with no red
light or stop sign run.

The five paragraphs below describe the 216 routes driven at `a100-gpu-vm-002`.

**OpenPilot** drives through openpilot's own longitudinal planner and its
driver-resume nudge (P), asked every 20 Hz tick, as in its 50-route cell. CARLA
crashed (signal 11) on three of its attempts. Routes 2943 and 3248 crashed as
they started and scored on their next attempt. Route 28111 had finished: the
evaluator had printed and registered its result (completed at 34.8 s of game
time, one collision) when CARLA crashed, so that result is the route's score.
No route needed a third attempt.

**METEOR** is asked at its declared 5 Hz, the last plan followed in between, and
CARLA never crashed on its attempts. As on 50 routes, it rarely gets moving: 189
of its 216 routes end under 1% route completion. The 30 s rule ended 138 of them,
Bench2Drive's own 60 s blocked test 44 (the 30 s clock pauses while the car waits
at a red light) and the over-time rule 7. No route is a success; its one ability credit is Traffic signs, for 3 of 94 routes
that got past their first junction with no red light or stop sign run. Its comfort
is that of a car that barely moved. Bench2Drive's minimum-speed check runs on every
route but records a value only each time the car covers another twentieth of it,
so METEOR's efficiency is over the 26 routes it drove at least 5% of (OpenPilot's
is over 205).

**AutoE2E** is asked at its declared 10 Hz, the last plan followed in between,
with upstream's inputs: the measured ego history and the route raster. CARLA
crashed once, on route 3307's first attempt as it started, and the route scored
on its next. It moves off on every route but completes none: its median route
completion is 25.8%, and 172 of its 216 routes have a collision. The 30 s rule
ended 177 routes and the over-time rule 12. No route is a success; its one ability
credit is Traffic signs, for 11 of 94 routes that got past their first junction
with no red light or stop sign run.

**Alpamayo 1.5** is asked at its declared 10 Hz, the last plan followed in between,
with its three front cameras and the route as navigation text. CARLA crashed on
nine of its attempts, all on routes 3800, 23695 and 24071, three each, which scored
here under patch 0003 (*Routes set aside*); every other route scored on its first attempt. It completes 53 of its 216 routes, more than any other model
here, and is second to openpilot on driving score: 88 routes have a collision, and
the 30 s rule ended 110 and the over-time rule 22. Six routes are a success; its
best ability is Traffic signs, 49 of 94 routes.

**Alpamayo 2 Edge** is asked at its declared 10 Hz, the last plan followed in between,
with five of paddock's cameras, a telephoto crop of the front one, and the route as
navigation text; the controller follows its plan's own points every 0.5 s. CARLA
crashed once, on route 23670's first attempt, 66 s in, and the route scored on its
next. It completes 16 of its 216 routes, and none is a success: each of the 16 has an
infraction, and 142 of the 216 routes have a collision. Its median route completion
is 35%, and 19 routes end under 1%. The 30 s rule ended 166 routes and the
over-time rule 14. Its one ability credit is Traffic signs, for 52 of 94 routes that
got past their first junction with no red light or stop sign run, the most of any
model here (Alpamayo 1.5: 49).

### The 50 routes are not a sample of the 220

Every matrix cell lists the same 50 routes in its run's `config.routes_subset`.
Alpamayo 1.5 and Qwen-Drive score 49 of them, because route 3800 crashes CARLA at
their rate. The routes grew in two steps: 24 routes first (5 abilities × 5 routes,
minus 11715, which crashes CARLA), then 26 more. Nothing in this repository records
how the 26 were picked. All 26 are of types the first 24 already had, so they added
routes and no new type.

They cover **14 of the 44 scenario types**, so the other 30 types are not tested at
all:

| Routes | Scenario types |
|---:|---|
| 5 | Accident, DynamicObjectCrossing, InvadingTurn, PedestrianCrossing, YieldToEmergencyVehicle |
| 4 | ParkingCutIn, SignalizedJunctionLeftTurn |
| 3 | AccidentTwoWays, NonSignalizedJunctionLeftTurn, SignalizedJunctionRightTurn |
| 2 | ConstructionObstacle, EnterActorFlow, HighwayCutIn, MergerIntoSlowTraffic |

A score here says how a model drives these 14 types. Do not compare it with a
published 220-route score.

### Bench2Drive — 50 routes

Five models and constant velocity at five fixed target speeds, evaluated on the
same 50 routes. DS = mean driving score; RC = mean route completion.
**Progress km** is `Σ route_length_m × RC/100 / 1000` — how far each system was
actually exposed, and the denominator Bench2Drive's own aggregate uses. The
infraction columns are **recorded counts, not rates**, and the exposures differ
by nearly 2× (DriveJEPA 2.14 km against CV 3 m/s's 4.09), so compare them through
the per-km table below rather than across this one.

| Model/system | Routes | DS ↑ | RC ↑ (%) | Progress km | Ped. collision ↓ | Vehicle collision ↓ | Layout collision ↓ | Red light ↓ | Stop sign ↓ | Outside lanes ↓ | Deviation ↓ | Blocked ↓ | Emergency yield ↓ | Min-speed entries | Route timeout ↓ | Scenario timeout ↓ | Collisions total ↓ | Routes with collision ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DriveJEPA | 50/50 | 31.71 | 39.10 | 2.14 | 2 | 3 | 3 | 1 | 1 | 7 | 6 | 17 | 3 | 338 | 0 | 0 | 8 | 8/50 |
| VisionPilot | 50/50 | 47.82 | 71.19 | 3.92 | 6 | 23 | 13 | 11 | 3 | 11 | 10 | 2 | 4 | 655 | 0 | 0 | 42 | 29/50 |
| Alpamayo 1.5 (nav) | 50/50 | 43.04 | 72.32 | 3.98 | 3 | 42 | 1 | 0 | 0 | 22 | 3 | 9 | 1 | 660 | 0 | 0 | 46 | 27/50 |
| OpenPilot † | 50/50 | — | — | 3.46 | 3 | 10 | 5 | 5 | 4 | 4 | 9 | 10 | 4 | 587 | 0 | 0 | 18 | 14/50 |
| QwenDrive ‡ | 50/50 | 12.92 | 50.19 | 2.68 | 0 | 50 | 60 | 1 | 0 | 46 | 9 | 16 | 0 | 437 | 0 | 0 | 110 | 45/50 |
| CV (fixed 3 m/s) | 50/50 | 48.31 | 74.65 | 4.09 | 8 | 27 | 14 | 5 | 4 | 11 | 11 | 1 | 5 | 688 | 0 | 0 | 49 | 27/50 |
| CV (fixed 6 m/s) | 50/50 | 40.39 | 73.08 | 3.98 | 9 | 24 | 26 | 11 | 4 | 14 | 14 | 4 | 5 | 673 | 0 | 0 | 59 | 31/50 |
| CV (fixed 9 m/s) | 50/50 | 43.57 | 72.70 | 3.97 | 6 | 24 | 14 | 11 | 4 | 13 | 15 | 3 | 4 | 667 | 0 | 0 | 44 | 29/50 |
| CV (fixed 12 m/s) | 50/50 | 42.19 | 72.12 | 3.92 | 4 | 35 | 16 | 11 | 4 | 14 | 13 | 3 | 4 | 659 | 0 | 0 | 55 | 28/50 |
| CV (fixed 15 m/s) | 50/50 | 41.45 | 73.68 | 4.02 | 4 | 37 | 17 | 11 | 4 | 15 | 15 | 4 | 4 | 676 | 0 | 0 | 58 | 28/50 |

† **OpenPilot has no DS or RC cell here, deliberately.** Its 24 historical routes
were driven with human resume assistance on 16 of them, and its 26 expansion
routes use a different upstream longitudinal setup; no single mean describes both,
so none is published and nothing ranks these recordings against the other systems. The
counts in its row are the recorded totals over all 50 routes. The scores are in
[OpenPilot, by recording set](#openpilot-by-recording-set), and its tracked run
carries the same split in `by_group` with `valid: false` on the pooled mean.
DriveJEPA uses a NAVSIM-v2 checkpoint zero-shot; VisionPilot uses a synthesized trajectory with an extrapolated tail.
‡ QwenDrive is zero-shot, on the three cameras it was trained for (front,
front-left, front-right), through the same tracker as every other row; its route
24333 entry is the valid rerun after a startup-guard fix. Its adapter is in this
tree, but its `model.yaml` does not declare `bench2drive`, so this row is
ingested from the recordings rather than re-drivable with `paddock run` —
[`docs/models/qwendrive.md`](../models/qwendrive.md).
(nav) marks the Alpamayo run that receives the route's navigation instruction (manoeuvre and distance) on the wire each tick.
CV rows hold the stated fixed target speed; the score depends strongly on the chosen speed, so all five bands are shown.

#### Collisions per progress km

Upstream divides every infraction except `outside_route_lanes` by the same
`km_driven`, so this is the form the counts above are comparable in. Raw counts
are the one form Bench2Drive itself never publishes.

| Model/system | Progress km | Ped. ↓ | Vehicle ↓ | Layout ↓ | Total ↓ |
|---|---:|---:|---:|---:|---:|
| DriveJEPA | 2.14 | 0.94 | 1.40 | 1.40 | 3.74 |
| VisionPilot | 3.92 | 1.53 | 5.87 | 3.32 | 10.72 |
| Alpamayo 1.5 (nav) | 3.98 | 0.75 | 10.56 | 0.25 | 11.56 |
| QwenDrive ‡ | 2.68 | 0.00 | 18.66 | 22.40 | 41.06 |
| CV (fixed 3 m/s) | 4.09 | 1.95 | 6.60 | 3.42 | 11.97 |
| CV (fixed 6 m/s) | 3.98 | 2.26 | 6.02 | 6.53 | 14.81 |
| CV (fixed 9 m/s) | 3.97 | 1.51 | 6.05 | 3.53 | 11.09 |
| CV (fixed 12 m/s) | 3.92 | 1.02 | 8.93 | 4.08 | 14.03 |
| CV (fixed 15 m/s) | 4.02 | 1.00 | 9.21 | 4.23 | 14.44 |

DriveJEPA's 3 vehicle collisions against VisionPilot's 23 is 1.40/km against
5.87/km once exposure is divided out, and part of even that is DriveJEPA having
the table's highest blocked count (17) — stationary, not safe. QwenDrive is the
other direction: 41.06 collisions per progress km, an order of magnitude above
every other row. OpenPilot is in its own block below; its two recording sets are
not pooled into a rate either.

#### Minimum-speed normalization

| Model/system | Recorded entries | Below 100% ↓ (%) |
| --- | ---: | ---: |
| DriveJEPA | 338 | 59.17 |
| VisionPilot | 655 | 21.22 |
| Alpamayo 1.5 (nav) | 660 | 44.09 |
| QwenDrive ‡ | 437 | 53.32 |
| CV (fixed 3 m/s) | 688 | 67.73 |
| CV (fixed 6 m/s) | 673 | 46.66 |
| CV (fixed 9 m/s) | 667 | 13.04 |
| CV (fixed 12 m/s) | 659 | 9.71 |
| CV (fixed 15 m/s) | 676 | 7.99 |

“Below 100%” is the share of recorded ratios below background-traffic speed, not
a safety violation rate: B2D records a ratio at each distance checkpoint even
when the ego is faster than traffic, and lawful stops produce ratios below 100%.
**Entries per progress km is not published**, because it cannot separate these
systems: the checkpoint grid splits *each* route into 20 parts of its own length,
so a route contributes ~20 entries however long it is, and the quantity reduces
to 20 / (completion-weighted mean route length) — 181.7 to 187.3 across all ten
systems, a 3.1% spread, against the 8.5× spread the speed column shows over the
same rows. What is left is the route mix and how far each system got, not how
fast it drove. `below_100_percent` is the column carrying the speed signal;
`entries_per_progress_km` stays in the JSON with that caveat attached.
OpenPilot's entries are in its own block; the two recording sets are not pooled here either.

#### OpenPilot, by recording set

Three different experiments, kept apart. They are never averaged together, and the
pooled 50-route mean they would produce is withheld from
`bench2drive-speed-normalization.json` for the same reason.

| Recording set | Routes | DS ↑ | RC ↑ (%) | Min-speed entries | Below 100% ↓ (%) |
|---|---:|---:|---:|---:|---:|
| Historical 24 — **assisted**, human resume on 16 of 24 | 24 | 53.62 | 66.81 | 300 | 36.00 |
| Expansion 26 — unassisted, different upstream longitudinal setup | 26 | 43.01 | 60.45 | 287 | 58.54 |
| Unassisted 24 estimate ◆ — assisted runs censored at the first resume | 24 | 30.09 | 30.76 | — | — |

The third row is the reconstruction behind ◆, not a measurement (the support
matrix showed it until OpenPilot's valid 50-route run replaced it): 16 routes are censored before intervention and eight had no
intervention. Its per-route values are
[`openpilot-24-infractions.csv`](openpilot-24-infractions.csv), and
every record in the pooled JSON now carries an `assistance` block, so the assisted
and unassisted subsets can be recomputed from the linked file alone.

A second OpenPilot run, driven on 29 Oct 2026 for this cell before the run of its
declared setup replaced the estimate, is kept and does not rank:
[`bench2drive/openpilot/native50-20hz-40c29d24c37d542a-f68000`](../../results/bench2drive/openpilot/native50-20hz-40c29d24c37d542a-f68000/run.json).
One setup on every route — no resume assistance, openpilot's own longitudinal plan,
the tinygrad backend on CUDA, no early stop — at 20 Hz: DS 30.91, RC 39.49 over all
50 routes, none lost. It set the device and backend openpilot's `model.yaml`
declares to other values, so `paddock ingest` writes it `valid: false`. It differs
from the ranked run in the backend, the nudge and the early stop at once, so the
gap between the two is not the effect of any one of them.

#### Constant velocity — the speed sweep

The baseline is not one experiment. All five targets were driven over the same
50 routes; the 6 m/s row is the one carried into the tables above.

| Target speed (m/s) | Routes | DS ↑ | RC ↑ (%) |
|---:|---:|---:|---:|
| 3 | 50/50 | 48.31 | 74.65 |
| 6 | 50/50 | 40.39 | 73.08 |
| 9 | 50/50 | 43.57 | 72.70 |
| 12 | 50/50 | 42.19 | 72.12 |
| 15 | 50/50 | 41.45 | 73.68 |

This fixes the target speed rather than holding the zero speed at route start;
the path is straight in the ego frame, not a route-following reference. The
**48.31 ♣**, constant velocity's cell in the 50-route column, is the 3 m/s target over all 50 routes
(RC 74.65); the same setting scores 47.94 over the *historical 24* (RC 74.68), and
the two are separate runs in the store:
[all 50](../../results/bench2drive/constant_velocity/pooled50-3mps-40c29d24c37d542a-02b6ac/run.json)
· [historical 24](../../results/bench2drive/constant_velocity/20260908T084921-804913/run.json).

[Calculation](bench2drive-speed-normalization.md) · [Recorded data](bench2drive-speed-normalization.json)

#### Native inference rate — three models re-driven

Every row above is driven at **20 Hz**: one inference per simulator tick, which is
a property of the protocol, not of the models. Three of them were built to replan
far more slowly. Re-driving the same 50 routes at that slower rate — 18–20 Sep 2026,
same routes, same `waypoint_dt`, same tracker, `PADDOCK_INFER_HZ` the only knob
turned deliberately — scores all three higher, so **the 20 Hz protocol understates
them**.

| Model | Native rate | Routes | DS 20 Hz | DS native ↑ | RC 20 Hz | RC native ↑ | Routes completed |
|---|---:|---:|---:|---:|---:|---:|---:|
| DriveJEPA | 2 Hz | 50/50 | 31.71 | **57.60** | 39.10 | 70.97 | 5 → 23 |
| Alpamayo 1.5 (nav) | 10 Hz | 49/50 | 43.20 | **55.82** | 73.07 | 76.52 | 24 → 27 |
| QwenDrive ‡ | 2 Hz | 49/50 | 12.94 | **17.08** | 50.64 | 64.30 | 6 → 14 |

The 20 Hz columns are the published recordings **restricted to the routes scored at
both rates**, so for Alpamayo 1.5 and QwenDrive they are not the all-50 means in the
table above. DriveJEPA and QwenDrive gain by driving further instead of stalling
(blocked 17 → 7 and 16 → 10), which also raises their collision counts; Alpamayo 1.5
is the only one that gets safer — infraction penalty 0.648 → 0.725, vehicle
collisions 42 → 23. **A higher score here is partly more exposure, not only better
driving** — though normalized for that exposure all three collide *less* often per
progress-km (DriveJEPA 3.74 → 3.05, Alpamayo 1.5 11.76 → 6.50, QwenDrive 41.48 →
31.25), so the extra distance is not bought with a higher collision rate. Route 3800 is unscorable for Alpamayo 1.5 and QwenDrive (CARLA segfaults;
DriveJEPA completes it and scores 100) and is recorded as requested-and-never-scored
— `n_failed: 1`, `status: partial` — never as a zero. **OpenPilot's native rate is
20 Hz**, so its published run is already its native-rate run, and VisionPilot was not
re-run; nothing here restates either. The rate is recorded per run in
`config.model_env`, not derived from `model.yaml`. They were driven before the
adapter honoured a rate on `main`; it now does (a model's `planning_hz`, above),
and Drive-JEPA (2 Hz) and Alpamayo 1.5 (10 Hz) declare theirs, so a clean checkout
drives each at that rate by default. CARLA re-runs are not bit-reproducible, so these stay landed results. `paddock ingest` writes all three `valid: true`. All three **rank** on the board. Their native scores are the Bench2Drive cells of the support matrix for
these three models (※). `model_env` also differs in more than the rate — thread counts, a trace
sink, `ALPAMAYO_NAV` — each argued immaterial and none measured to be; the
[page](bench2drive-native-rate.md) books that as argued, not
verified.

Tracked runs, one per model:
[DriveJEPA](../../results/bench2drive/drivejepa/native50-2hz-40c29d24c37d542a-447e23/run.json) ·
[Alpamayo 1.5](../../results/bench2drive/alpamayo15/native50-10hz-084418258d833a9f-c4d076/run.json) ·
[QwenDrive](../../results/bench2drive/qwendrive/native50-2hz-084418258d833a9f-9b2bc9/run.json)

[Protocol, full infraction breakdown, and what is argued rather than measured](bench2drive-native-rate.md) · [Per-route records](bench2drive-native-rate.json)

Tracked run records for every row above, recomputed from the per-route `results.json`
files by `paddock ingest` (`[[ingest.bench2drive]]`, one pooled closed-loop run per
model or speed band): `results/bench2drive/<model>/pooled50-*`. `paddock report` reads
them like any other run.

